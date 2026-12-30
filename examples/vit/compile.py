"""Step 1, on an x86 host with torch and hbdk4: python3 compile.py <out dir> [threads]"""

import sys

import torch
from model import build
from torch import nn

import bputrain as bt

BATCH, DECAY = 64, 0.05


def groups(model):
    """Biases and the weights of layer normalization without weight decay, as usual."""
    return [{"params": [p for p in model.parameters() if p.dim() > 1]},
            {"params": [p for p in model.parameters() if p.dim() == 1], "weight_decay": 0}]


if __name__ == "__main__":
    batch, model = (torch.zeros(BATCH, 3, 32, 32), torch.zeros(BATCH, dtype=torch.long)), build()
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.AdamW(groups(model), weight_decay=DECAY), example=batch,
               out=sys.argv[1], jobs=jobs)
